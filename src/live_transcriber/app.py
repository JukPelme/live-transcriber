"""Оконное приложение: старт/стоп, настройки, живой лог. tkinter, без внешних зависимостей.

Запуск: LiveTranscriber.bat (без консоли) или `python -m live_transcriber.app`.
Настройки окна хранятся в app_settings.json рядом с конфигами и перекрывают выбранный yaml.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

from .config import load_config

SETTINGS_FILE = "app_settings.json"
NO_GAME = "(нет)"
OPENROUTER = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "google/gemini-3.5-flash-lite"    # если в пресете не OpenRouter

WHISPER_MODELS = ["large-v3-turbo", "large-v3", "medium", "small"]
LANGS = ["ja", "ru", "en", "ko", "zh", "auto"]
MT_MODELS = ["facebook/nllb-200-distilled-1.3B", "facebook/nllb-200-distilled-600M"]


def resolve_llm(url: str, model: str, cfg) -> tuple[str, str]:
    """Сервер и модель перевода из полей окна поверх пресета.

    Пустой сервер — как в пресете. Пустая модель на сервере из пресета — модель пресета. Пустая
    модель на OpenRouter — OPENROUTER_MODEL: раньше пустое поле означало «первая модель с сервера»,
    а у OpenRouter это любая из сотен (26.10 — Kimi K3.1 Pro). На LM Studio пустая модель — как
    раньше, загруженная там.
    """
    t = cfg.translation
    url = (url or "").strip() or t.llm_base_url
    model = (model or "").strip()
    if not model:
        if url.rstrip("/") == (t.llm_base_url or "").rstrip("/") and t.llm_model:
            model = t.llm_model
        elif "openrouter.ai" in url:
            model = OPENROUTER_MODEL
    return url, model

# Палитра
BG = "#1e1e1e"; BG2 = "#2a2a2a"; FG = "#e6e6e6"; DIM = "#9a9a9a"; ACCENT = "#c8ff4d"; RED = "#ff6b6b"


def _project_dir() -> Path:
    """Папка с config*.yaml: cwd, а если там нет конфигов — папка пакета/../.."""
    cwd = Path.cwd()
    if any(cwd.glob("config*.yaml")):
        return cwd
    here = Path(__file__).resolve().parent.parent.parent
    return here if any(here.glob("config*.yaml")) else cwd


class App:
    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        from .dpi import apply_tk_scaling

        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.dpi_scale = apply_tk_scaling(self.root)
        self.root.title("Live Transcriber")
        self.root.configure(bg=BG)
        self.root.minsize(560, 620)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.project_dir = _project_dir()
        os.chdir(self.project_dir)  # sessions/, overlay_state.json — рядом с конфигами

        self.pipeline = None
        self.overlay = None
        self.running = False
        self.starting = False
        self._events: queue.Queue = queue.Queue()

        self.settings = self._load_settings()
        self._build_ui()
        self._apply_settings_to_ui()
        self.root.after(100, self._poll_events)
        threading.Thread(target=self._fill_devices, daemon=True).start()
        threading.Thread(target=self._probe_gpu, daemon=True).start()

    # ------------------------------------------------------------ settings
    def _load_settings(self) -> dict:
        p = self.project_dir / SETTINGS_FILE
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                pass
        return {}

    def _save_settings(self) -> None:
        s = {
            "config": self.v_config.get(),
            "device": self.v_device.get(),
            "model": self.v_model.get(),
            "asr": self.v_asr.get(),
            "rolling": self.v_rolling.get(),
            "int8": self.v_int8.get(),
            "language": self.v_lang.get(),
            "translate": self.v_translate.get(),
            "tgt_lang": self.v_tgt.get(),
            "mt_model": self.v_mt_model.get(),
            "backend": self.v_backend.get(),
            "llm_url": self.v_llm_url.get(),
            "llm_model": self.v_llm_model.get(),
            "overlay": self.v_overlay.get(),
            "show_original": self.v_show_orig.get(),
            "domain": self.v_domain.get(),
            "names": self.v_names.get(),
            "game": self.v_game.get(),
            "spk_on": self.v_spk_on.get(),
            "spk_profile": self.v_spk_profile.get(),
            "spk_thr": self.v_spk_thr.get(),
            "tw_on": self.v_tw_on.get(),
            "tw_chan": self.v_tw_chan.get(),
            "tw_delay": self.v_tw_delay.get(),
            "tw_show": self.v_tw_show.get(),
            "geometry": self.root.geometry(),
        }
        try:
            (self.project_dir / SETTINGS_FILE).write_text(
                json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _apply_settings_to_ui(self) -> None:
        s = self.settings
        configs = sorted(p.name for p in self.project_dir.glob("config*.yaml")) or ["config.yaml"]
        self.cb_config["values"] = configs
        # Личный config-my-stream.yaml (вне git) ложится поверх пресета: его правки переживают pull,
        # а новые настройки пресета до него доходят (config.overlay_config)
        default_cfg = next((c for c in configs if c.startswith("config-my-stream")),
                           "config-stream.yaml" if "config-stream.yaml" in configs else configs[0])
        self.v_config.set(s.get("config", default_cfg))
        self.v_device.set(s.get("device", "(по умолчанию)"))
        self.v_model.set(s.get("model", "large-v3-turbo"))
        self.v_asr.set(s.get("asr", "whisper"))
        self.v_rolling.set(s.get("rolling", False))
        self.v_int8.set(s.get("int8", False))
        self.v_lang.set(s.get("language", "ja"))
        self.v_translate.set(s.get("translate", True))
        self.v_tgt.set(s.get("tgt_lang", "ru"))
        self.v_mt_model.set(s.get("mt_model", MT_MODELS[0]))
        self.v_backend.set(s.get("backend", "llm"))
        # Сервер, модель и игра по умолчанию — из пресета. Раньше окно ставило LM Studio с пустой
        # моделью и молча перекрывало ими пресет (OpenRouter + flash-lite через google-ai-studio)
        preset = self._preset()
        t = preset.translation if preset is not None else None
        self.v_llm_url.set(s.get("llm_url") or (t.llm_base_url if t else "http://localhost:1234/v1"))
        self.v_llm_model.set(s.get("llm_model", "") if "llm_model" in s else (t.llm_model if t else ""))
        self.v_overlay.set(s.get("overlay", True))
        self.v_show_orig.set(s.get("show_original", True))
        self.v_domain.set(s.get("domain", ""))
        self.v_names.set(s.get("names", ""))
        from .game_terms import list_games
        self.cb_game["values"] = [NO_GAME] + list_games(self.project_dir)
        game = s.get("game")
        self.v_game.set(game if game is not None else ((t.game if t else "") or NO_GAME))
        self._refresh_help()
        self.v_spk_on.set(s.get("spk_on", False))
        self.v_spk_thr.set(float(s.get("spk_thr", 0.35)))
        self._refresh_profiles(s.get("spk_profile", ""))
        self.v_tw_on.set(s.get("tw_on", False))
        self.v_tw_chan.set(s.get("tw_chan", ""))
        self.v_tw_delay.set(float(s.get("tw_delay", 4.0)))
        self.v_tw_show.set(s.get("tw_show", False))
        if s.get("geometry"):
            try:
                self.root.geometry(s["geometry"])
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ ui
    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except Exception:  # noqa: BLE001
            pass
        st.configure(".", background=BG, foreground=FG, fieldbackground=BG2, font=("Segoe UI", 10))
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Dim.TLabel", foreground=DIM)
        st.configure("Status.TLabel", font=("Segoe UI", 11, "bold"))
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.map("TCheckbutton", background=[("active", BG)])
        st.configure("TCombobox", fieldbackground=BG2, background=BG2, foreground=FG, arrowcolor=FG)
        st.map("TCombobox", fieldbackground=[("readonly", BG2)], foreground=[("readonly", FG)])
        st.configure("TButton", background=BG2, foreground=FG, padding=6)
        st.map("TButton", background=[("active", "#3a3a3a")])
        st.configure("Start.TButton", background=ACCENT, foreground="#111", font=("Segoe UI", 11, "bold"), padding=8)
        st.map("Start.TButton", background=[("active", "#d9ff7a"), ("disabled", "#555")])
        st.configure("Stop.TButton", background=RED, foreground="#111", font=("Segoe UI", 11, "bold"), padding=8)
        st.map("Stop.TButton", background=[("active", "#ff8a8a")])
        self.root.option_add("*TCombobox*Listbox.background", BG2)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

        pad = {"padx": 10, "pady": 4}
        top = ttk.Frame(self.root); top.pack(fill="x", **pad)
        self.lbl_status = ttk.Label(top, text="Остановлено", style="Status.TLabel")
        self.lbl_status.pack(side="left")
        self.lbl_gpu = ttk.Label(top, text="", style="Dim.TLabel")
        self.lbl_gpu.pack(side="right")
        # Живые итоги раз в 5 с: через сколько субтитр, сколько речи дошло до экрана, что съело больше всего.
        # Раньше это было видно только в итоге после Стопа
        self.lbl_live = ttk.Label(self.root, text="", style="Dim.TLabel")
        self.lbl_live.pack(fill="x", padx=10)
        self._live_job = None

        btns = ttk.Frame(self.root); btns.pack(fill="x", **pad)
        self.btn_start = ttk.Button(btns, text="▶  Старт", style="Start.TButton", command=self._on_start)
        self.btn_start.pack(side="left", fill="x", expand=True)
        self.btn_stop = ttk.Button(btns, text="■  Стоп", style="Stop.TButton", command=self._on_stop, state="disabled")
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=(6, 0))

        ctl = ttk.Frame(self.root); ctl.pack(fill="x", **pad)
        self.btn_pause = ttk.Button(ctl, text="Пауза", command=self._on_pause, state="disabled")
        self.btn_pause.pack(side="left")
        self.btn_marker = ttk.Button(ctl, text="Маркер", command=self._on_marker, state="disabled")
        self.btn_marker.pack(side="left", padx=6)
        self.btn_ovl = ttk.Button(ctl, text="Оверлей: выкл", width=16, command=self._on_toggle_overlay, state="disabled")
        self.btn_ovl.pack(side="left")
        self.btn_ovl_home = ttk.Button(ctl, text="На главный экран", command=self._on_recenter_overlay,
                                       state="disabled")
        self.btn_ovl_home.pack(side="left", padx=6)
        ttk.Button(ctl, text="Папка сессий", command=self._open_sessions).pack(side="right")

        # --- вкладки. Шапка выше (Старт/Стоп, Пауза, Маркер, Оверлей) видна на обеих. Раньше настройки
        # с подсказкой стояли над логом и на 150% сжимали его до двух строк
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", background=BG2, foreground=DIM, padding=(16, 5))
        st.map("TNotebook.Tab", background=[("selected", "#3a3a3a")], foreground=[("selected", FG)])
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, **pad)
        tab_set, self.tab_log = ttk.Frame(self.tabs, padding=6), ttk.Frame(self.tabs, padding=6)
        self.tabs.add(tab_set, text="Настройки")
        self.tabs.add(self.tab_log, text="Перевод")

        # --- настройки
        box = ttk.LabelFrame(tab_set, text=" Применяются при Старте ")
        box.pack(fill="x", pady=(6, 0))
        box.columnconfigure(1, weight=1)
        self.v_config = tk.StringVar(); self.v_device = tk.StringVar()
        self.v_model = tk.StringVar(); self.v_lang = tk.StringVar()
        self.v_translate = tk.BooleanVar(); self.v_tgt = tk.StringVar(); self.v_mt_model = tk.StringVar()
        self.v_overlay = tk.BooleanVar(); self.v_show_orig = tk.BooleanVar()

        def row(r, label, widget):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", padx=8, pady=3)
            widget.grid(row=r, column=1, sticky="ew", padx=8, pady=3)

        self.cb_config = ttk.Combobox(box, textvariable=self.v_config, state="readonly")
        row(0, "Конфиг", self.cb_config)
        self.cb_config.bind("<<ComboboxSelected>>", lambda e: self._refresh_help())
        self.cb_device = ttk.Combobox(box, textvariable=self.v_device, state="readonly", values=["(по умолчанию)"])
        row(1, "Устройство вывода", self.cb_device)
        self.v_asr = tk.StringVar()
        ar = ttk.Frame(box)
        ttk.Radiobutton(ar, text="Whisper", variable=self.v_asr, value="whisper").pack(side="left")
        ttk.Combobox(ar, textvariable=self.v_model, values=WHISPER_MODELS, width=16).pack(side="left", padx=(4, 14))
        ttk.Radiobutton(ar, text="Qwen3-ASR 1.7B", variable=self.v_asr, value="qwen3-asr").pack(side="left")
        self.v_rolling = tk.BooleanVar(); self.v_int8 = tk.BooleanVar()
        ttk.Checkbutton(ar, text="контекст", variable=self.v_rolling).pack(side="left", padx=(14, 0))
        ttk.Checkbutton(ar, text="int8 (−1 ГБ VRAM)", variable=self.v_int8).pack(side="left", padx=(10, 0))
        row(2, "Распознавание", ar)
        row(3, "Язык речи", ttk.Combobox(box, textvariable=self.v_lang, values=LANGS, width=8))
        tr = ttk.Frame(box)
        ttk.Checkbutton(tr, text="Переводить на", variable=self.v_translate).pack(side="left")
        ttk.Combobox(tr, textvariable=self.v_tgt, values=["ru", "en"], width=5).pack(side="left", padx=6)
        row(4, "Перевод", tr)
        be = ttk.Frame(box)
        self.v_backend = tk.StringVar()
        ttk.Radiobutton(be, text="LLM (с контекстом)", variable=self.v_backend, value="llm").pack(side="left")
        ttk.Radiobutton(be, text="NLLB (без контекста)", variable=self.v_backend, value="nllb").pack(side="left", padx=12)
        row(5, "Движок перевода", be)
        self.v_llm_url = tk.StringVar(); self.v_llm_model = tk.StringVar()
        lf = ttk.Frame(be.master)
        # Пресеты: локально (VRAM ~7 ГБ) или OpenRouter (0 VRAM, +1.5 с лага, ~1-3 цента за стрим) — на время игры
        ttk.Button(lf, text="LM Studio", width=9, command=lambda: self._llm_preset("lmstudio")).pack(side="left")
        ttk.Button(lf, text="OpenRouter", width=10, command=lambda: self._llm_preset("openrouter")).pack(side="left", padx=(2, 6))
        ttk.Entry(lf, textvariable=self.v_llm_url, width=24).pack(side="left")
        ttk.Label(lf, text=" модель:").pack(side="left")
        ttk.Entry(lf, textvariable=self.v_llm_model, width=22).pack(side="left", fill="x", expand=True)
        row(6, "LLM сервер", lf)
        row(7, "Модель NLLB", ttk.Combobox(box, textvariable=self.v_mt_model, values=MT_MODELS))
        ov = ttk.Frame(box)
        ttk.Checkbutton(ov, text="Субтитры поверх экрана", variable=self.v_overlay).pack(side="left")
        ttk.Checkbutton(ov, text="показывать оригинал", variable=self.v_show_orig).pack(side="left", padx=12)
        row(8, "Оверлей", ov)
        # Под конкретный стрим: кто говорит и имена. Идёт и в промпт LLM, и в подсказку Whisper
        self.v_domain = tk.StringVar(); self.v_names = tk.StringVar()
        row(9, "Контекст стрима", ttk.Entry(box, textvariable=self.v_domain))
        row(10, "Имена и термины", ttk.Entry(box, textvariable=self.v_names))
        # Словарь игры — только в перевод. Раньше стрим всегда шёл со словарём Deadlock из пресета,
        # а на BOMBANANA он вредит: «アプラム» становилось героем «Абрамс»
        self.v_game = tk.StringVar()
        self.cb_game = ttk.Combobox(box, textvariable=self.v_game, state="readonly", width=20)
        row(11, "Игра (словарь)", self.cb_game)
        self.cb_game.grid(sticky="w")
        # Фильтр голоса стримера: чужие голоса (бот-озвучка чата, гости) не распознаются
        self.v_spk_on = tk.BooleanVar(); self.v_spk_profile = tk.StringVar(); self.v_spk_thr = tk.DoubleVar()
        sp = ttk.Frame(box)
        ttk.Checkbutton(sp, text="только стример", variable=self.v_spk_on, command=self._on_spk_change).pack(side="left")
        self.cb_profile = ttk.Combobox(sp, textvariable=self.v_spk_profile, state="readonly", width=16)
        self.cb_profile.pack(side="left", padx=(8, 4))
        ttk.Label(sp, text="порог").pack(side="left")
        self.sb_thr = ttk.Spinbox(sp, from_=0.20, to=0.80, increment=0.05, textvariable=self.v_spk_thr, width=5,
                                  command=self._on_spk_change)
        self.sb_thr.pack(side="left", padx=(2, 8))
        self.btn_enroll = ttk.Button(sp, text="Записать голос (20с)", command=self._on_enroll)
        self.btn_enroll.pack(side="left")
        row(12, "Голос стримера", sp)
        # Чат Twitch по IRC: время сообщения → момент озвучки ботом
        self.v_tw_on = tk.BooleanVar(); self.v_tw_chan = tk.StringVar(); self.v_tw_delay = tk.DoubleVar(); self.v_tw_show = tk.BooleanVar()
        tw = ttk.Frame(box)
        ttk.Checkbutton(tw, text="чат IRC", variable=self.v_tw_on).pack(side="left")
        ttk.Label(tw, text=" канал").pack(side="left")
        ttk.Entry(tw, textvariable=self.v_tw_chan, width=18).pack(side="left", padx=(2, 8))
        ttk.Label(tw, text="задержка стрима, с").pack(side="left")
        ttk.Spinbox(tw, from_=0.0, to=15.0, increment=0.5, textvariable=self.v_tw_delay, width=5).pack(side="left", padx=(2, 8))
        ttk.Checkbutton(tw, text="показывать чат", variable=self.v_tw_show).pack(side="left")
        row(13, "Twitch", tw)
        # Текст подсказки собирает _refresh_help: в нём модель из выбранного пресета. Перенос по ширине вкладки:
        # колонкой в 520 px на 150% подсказка занимала 20 строк
        self.lbl_help = ttk.Label(box, text="", style="Dim.TLabel", justify="left", wraplength=520)
        self.lbl_help.grid(row=14, column=0, columnspan=2, sticky="w", padx=8, pady=(2, 6))
        # Ответы на кнопки этой вкладки (OpenRouter, «Записать голос»): лог на другой вкладке их не покажет
        self.lbl_note = ttk.Label(tab_set, text="", style="Dim.TLabel", justify="left", wraplength=520)
        self.lbl_note.pack(fill="x", padx=8, pady=(4, 0))

        def fit(e) -> None:
            for lbl in (self.lbl_help, self.lbl_note):
                lbl.configure(wraplength=max(300, e.width - 24))
        box.bind("<Configure>", fit)
        st.configure("TRadiobutton", background=BG, foreground=FG)
        st.map("TRadiobutton", background=[("active", BG)])
        st.configure("TEntry", fieldbackground=BG2, foreground=FG, insertcolor=FG)
        self._setup_clipboard()

        # --- лог. Идёт за новыми строками, только пока стоит в конце: прокрутил вверх — вид на месте
        from .log_view import FollowLog
        bottom = ttk.Frame(self.tab_log); bottom.pack(side="bottom", fill="x", pady=(4, 0))
        ttk.Button(bottom, text="Очистить лог", command=self._clear_log).pack(side="right")
        logf = ttk.Frame(self.tab_log); logf.pack(fill="both", expand=True, pady=(6, 0))
        self.log = tk.Text(logf, bg="#141414", fg=FG, insertbackground=FG, wrap="word",
                           font=("Segoe UI", 11), relief="flat", padx=8, pady=6, state="disabled")
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.log.tag_configure("tr", foreground="#ffffff", font=("Segoe UI", 12, "bold"))
        self.log.tag_configure("orig", foreground=DIM, font=("Segoe UI", 10))
        self.log.tag_configure("ts", foreground=ACCENT, font=("Consolas", 10))
        self.log.tag_configure("status", foreground=DIM, font=("Segoe UI", 10, "italic"))
        self.log.tag_configure("err", foreground=RED)
        st.configure("Jump.TButton", background=ACCENT, foreground="#111", padding=(10, 3))
        st.map("Jump.TButton", background=[("active", "#d9ff7a")])
        # Держим лог в рамках (2000 строк), иначе за часовой стрим разрастётся
        self.logv = FollowLog(self.log, sb, ttk.Button(logf, text="↓ К последним строкам", style="Jump.TButton"),
                              max_lines=2000)

    def _setup_clipboard(self) -> None:
        """Ctrl+C/V/X/A по коду клавиши: tkinter на Windows с русской раскладкой их иначе не видит.
        Плюс меню по правой кнопке для полей ввода."""
        tk = self.tk
        codes = {86: "<<Paste>>", 67: "<<Copy>>", 88: "<<Cut>>", 65: "<<SelectAll>>"}

        def on_ctrl(e):
            ev = codes.get(e.keycode)
            if ev:
                e.widget.event_generate(ev)
                return "break"

        for cls in ("TEntry", "Entry", "TCombobox", "Text"):
            self.root.bind_class(cls, "<Control-KeyPress>", on_ctrl)

        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Вставить", command=lambda: self._clip_target.event_generate("<<Paste>>"))
        menu.add_command(label="Копировать", command=lambda: self._clip_target.event_generate("<<Copy>>"))
        menu.add_command(label="Вырезать", command=lambda: self._clip_target.event_generate("<<Cut>>"))
        menu.add_separator()
        menu.add_command(label="Выделить всё", command=lambda: self._clip_target.event_generate("<<SelectAll>>"))
        self._clip_target = None

        def on_rclick(e):
            self._clip_target = e.widget
            try:
                e.widget.focus_set()
                menu.tk_popup(e.x_root, e.y_root)
            finally:
                menu.grab_release()
            return "break"

        for cls in ("TEntry", "Entry", "TCombobox"):
            self.root.bind_class(cls, "<Button-3>", on_rclick)

    # ------------------------------------------------------------- helpers
    def _append(self, text: str, tag: str = "status") -> None:
        self.logv.write([(text + "\n", tag)])
        if self.tabs.select() != str(self.tab_log):
            self.lbl_note.configure(text=text, foreground=RED if tag == "err" else DIM)

    def _clear_log(self) -> None:
        self.logv.clear()

    def _set_status(self, text: str, color: str = FG) -> None:
        self.lbl_status.configure(text=text, foreground=color)

    def _preset(self):
        """Выбранный конфиг (пресет и личный поверх) без полей окна; None — не прочитался.
        Без проверки GPU: открытие окна не должно ждать импорта torch."""
        try:
            return load_config(self.project_dir / self.v_config.get(), resolve_device=False)
        except Exception:  # noqa: BLE001
            return None

    def _refresh_help(self) -> None:
        """Подсказка под настройками — с моделью перевода из выбранного пресета."""
        p = self._preset()
        t = p.translation if p is not None else None
        if t is not None and t.llm_model:
            prov = getattr(t, "llm_provider", "")
            mt = t.llm_model + (f" через {prov}" if prov and "openrouter.ai" in t.llm_base_url else "")
        elif t is not None and "openrouter.ai" not in t.llm_base_url:
            mt = f"LM Studio ({t.llm_base_url}), модель — загруженная там"
        else:
            mt = OPENROUTER_MODEL
        self.lbl_help.configure(text=(
            "Контекст: кто говорит (пол!), о чём — одной фразой. Имена: через запятую, по-японски, "
            "при желании «имя=перевод». Пусто = из yaml.\n"
            f"Перевод: пустые поля = как в пресете, сейчас {mt}. На OpenRouter пустая модель = "
            f"{OPENROUTER_MODEL}, ключ — в переменной окружения OPENROUTER_API_KEY. LM Studio: "
            "Developer → Start Server.\n"
            "Игра: словарь героев и объектов карты, только в перевод. На BOMBANANA выбирай bombanana: "
            "словарь Deadlock там вредит.\n"
            "Оверлей: тянуть за текст, колесо — размер, ПКМ — меню.\n"
            "Twitch: чат по IRC без токена; сообщение пришло → через «задержку» бот его читает → "
            "такие сегменты режутся жёстче. Работает только в живом эфире.\n"
            "Голос: нажми «Записать» в момент, когда говорит только стример, ~20 с речи. "
            "Чужой голос вырезается ВНУТРИ сегмента (окна 1.5 с). Порог 0.35: мягко, 0.45: жёстко. "
            "Лог: «пропуск» / «обрезано»."))

    def _show_live(self, stats) -> None:
        self.lbl_live.configure(text="Сейчас: " + stats.live_line())

    def _live_tick(self) -> None:
        """Раз в 5 с — живые итоги из пайплайна, пока он работает."""
        self._live_job = None
        p = self.pipeline
        if p is not None and self.running and getattr(p, "stats", None) is not None:
            self._show_live(p.stats)
            self._live_job = self.root.after(5000, self._live_tick)

    def _fill_devices(self) -> None:
        try:
            from .audio_capture import list_devices
            names = ["(по умолчанию)"] + [d["name"] for d in list_devices() if not d.get("is_loopback")]
        except Exception as e:  # noqa: BLE001
            names = ["(по умолчанию)"]
            self._events.put(("status", f"Список устройств недоступен: {e}"))
        self._events.put(("devices", names))

    def _probe_gpu(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_memory / 2**30
                self._events.put(("gpu", f"{name}, {vram:.0f} ГБ"))
            else:
                self._events.put(("gpu", "GPU не найден — будет CPU (медленно)"))
        except Exception as e:  # noqa: BLE001
            self._events.put(("gpu", f"torch: {e}"))

    def _open_sessions(self) -> None:
        p = self.project_dir / "sessions"
        p.mkdir(exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(p))  # type: ignore[attr-defined]
            else:
                import subprocess
                subprocess.Popen(["xdg-open", str(p)])
        except Exception as e:  # noqa: BLE001
            self._append(f"Не открыть папку: {e}", "err")

    # ------------------------------------------------------------ pipeline
    def _build_config(self):
        cfg = load_config(self.project_dir / self.v_config.get())
        dev = self.v_device.get()
        cfg.audio.device = None if dev.startswith("(") else dev
        cfg.transcription.model = self.v_model.get().strip() or cfg.transcription.model
        cfg.transcription.backend = self.v_asr.get() or "whisper"
        cfg.transcription.rolling_context = bool(self.v_rolling.get())
        if self.v_int8.get():
            cfg.transcription.compute_type = "int8_float16" if cfg.transcription.device == "cuda" else "int8"
        cfg.transcription.language = self.v_lang.get().strip() or cfg.transcription.language
        cfg.translation.enabled = bool(self.v_translate.get())
        if cfg.translation.enabled:
            cfg.translation.src_lang = cfg.transcription.language if cfg.transcription.language != "auto" else "ja"
            cfg.translation.tgt_lang = self.v_tgt.get().strip() or "ru"
            cfg.translation.model = self.v_mt_model.get().strip() or cfg.translation.model
            cfg.translation.backend = self.v_backend.get() or cfg.translation.backend
            self._preset_llm = cfg.translation.llm_model           # для строки «в пресете …» при старте
            cfg.translation.llm_base_url, cfg.translation.llm_model = resolve_llm(
                self.v_llm_url.get(), self.v_llm_model.get(), cfg)
        game = self.v_game.get().strip()
        cfg.translation.game = "" if game in ("", NO_GAME) else game
        cfg.overlay.enabled = bool(self.v_overlay.get())
        cfg.overlay.show_original = bool(self.v_show_orig.get())
        cfg.twitch.enabled = bool(self.v_tw_on.get())
        chan = self.v_tw_chan.get().strip()
        if chan:
            cfg.twitch.channel = chan.rstrip("/").split("/")[-1].lstrip("#")
        cfg.twitch.delay_s = float(self.v_tw_delay.get() or 4.0)
        cfg.twitch.show_chat = bool(self.v_tw_show.get())
        cfg.speaker.enabled = bool(self.v_spk_on.get())
        cfg.speaker.threshold = float(self.v_spk_thr.get() or 0.35)
        prof = self.v_spk_profile.get().strip()
        cfg.speaker.profile = str(self.project_dir / cfg.speaker.profiles_dir / f"{prof}.json") if prof and prof != "(нет)" else ""
        domain = self.v_domain.get().strip()
        if domain:
            cfg.translation.domain = domain
        names_raw = self.v_names.get().strip()
        if names_raw:
            # "吾輩=я (Коёри), ホロライブ=Hololive, クロヱ" → glossary + подсказка Whisper
            names = [n.strip() for n in names_raw.replace("、", ",").split(",") if n.strip()]
            gl = dict(cfg.translation.glossary)
            for n in names:
                k, _, v = n.partition("=")
                if v.strip():
                    gl[k.strip()] = v.strip()
            cfg.translation.glossary = gl
            cfg.transcription.initial_prompt = "、".join(n.partition("=")[0].strip() for n in names) + "。"
        cfg.output.console = False  # у pythonw нет stdout
        cfg.output.rich_console = False
        return cfg

    def _on_start(self) -> None:
        if self.running or self.starting:
            return
        self.tabs.select(self.tab_log)      # загрузка, ошибки и субтитры — в логе
        self._save_settings()
        try:
            cfg = self._build_config()
        except Exception as e:  # noqa: BLE001
            self._append(f"Конфиг не прочитался: {e}", "err")
            return
        self.starting = True
        self.btn_start.configure(state="disabled")
        self._set_status("Загрузка моделей…", ACCENT)
        mt = ""
        if cfg.translation.enabled:
            t = cfg.translation
            if t.backend == "llm":
                preset = getattr(self, "_preset_llm", "")
                mt = (f" → {t.tgt_lang} ({t.llm_model or 'первая модель сервера'}, {t.llm_base_url}"
                      + (f"; в пресете {preset}" if preset and preset != t.llm_model else "") + ")")
            else:
                mt = f" → {t.tgt_lang} ({t.model.split('/')[-1]})"
        asr = cfg.transcription.qwen_model.split("/")[-1] if cfg.transcription.backend == "qwen3-asr" else cfg.transcription.model
        game = f", словарь {cfg.translation.game}" if cfg.translation.game else ""
        self._append(f"Старт: {asr} / {cfg.transcription.language}{mt}{game}", "status")

        from .overlay import SubtitleOverlay
        from .pipeline import Pipeline

        self.overlay = None
        if cfg.overlay.enabled:
            self.overlay = SubtitleOverlay(
                badge_text=cfg.overlay.badge_text, badge_color=cfg.overlay.badge_color,
                lines=cfg.overlay.lines, font_size=cfg.overlay.font_size, font=cfg.overlay.font,
                show_original=cfg.overlay.show_original, fade_s=cfg.overlay.fade_s,
                position=cfg.overlay.position, margin_px=cfg.overlay.margin_px,
                width_ratio=cfg.overlay.width_ratio, master=self.root,
            )
            self.overlay.on_visibility = self._on_overlay_visibility
        self.pipeline = Pipeline(
            cfg, debug=False, keyboard=False, overlay=self.overlay,
            on_segment=lambda seg: self._events.put(("segment", seg)),
            on_status=lambda msg: self._events.put(("status", msg)),
        )

        def run():
            try:
                self.pipeline.start()
                self._events.put(("started", None))
            except Exception as e:  # noqa: BLE001
                self._events.put(("error", f"{e}\n{traceback.format_exc(limit=3)}"))
                try:
                    self.pipeline.stop()
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=run, daemon=True, name="pipeline-start").start()

    def _on_stop(self) -> None:
        if not self.pipeline:
            return
        self._set_status("Остановка…", DIM)
        self.btn_stop.configure(state="disabled")
        p = self.pipeline

        def run():
            try:
                p.stop()
            finally:
                self._events.put(("stopped", None))

        threading.Thread(target=run, daemon=True, name="pipeline-stop").start()

    def _on_pause(self) -> None:
        if self.pipeline and self.running:
            self.pipeline.toggle_pause()
            self.btn_pause.configure(text="Продолжить" if self.pipeline.paused else "Пауза")
            self._set_status("ПАУЗА" if self.pipeline.paused else "Работает", DIM if self.pipeline.paused else ACCENT)

    def _on_marker(self) -> None:
        if self.pipeline and self.running:
            self.pipeline.add_marker()

    def _llm_preset(self, which: str) -> None:
        if which == "openrouter":
            # Модель — как в пресете, если пресет на OpenRouter (раньше кнопка ставила qwen/qwen3.5-9b)
            p = self._preset()
            t = p.translation if p is not None else None
            self.v_llm_url.set(OPENROUTER)
            self.v_llm_model.set(t.llm_model if t is not None and "openrouter.ai" in t.llm_base_url
                                 and t.llm_model else OPENROUTER_MODEL)
            if not os.environ.get("OPENROUTER_API_KEY"):
                self._append("OPENROUTER_API_KEY не найден в переменных окружения: добавь и перезапусти приложение", "err")
            else:
                self._append("OpenRouter: ключ найден. Применится при следующем Старте", "status")
        else:
            self.v_llm_url.set("http://localhost:1234/v1")
            self.v_llm_model.set("")
            self._append("LM Studio: применится при следующем Старте", "status")

    def _refresh_profiles(self, select: str = "") -> None:
        pdir = self.project_dir / "profiles"
        names = sorted(p.stem for p in pdir.glob("*.json")) if pdir.exists() else []
        self.cb_profile["values"] = ["(нет)"] + names
        self.v_spk_profile.set(select if select in names else (names[0] if names else "(нет)"))

    def _on_spk_change(self) -> None:
        """Галочка/порог применяются на лету, без перезапуска."""
        if self.pipeline and self.running:
            try:
                self.pipeline.set_speaker_filter(bool(self.v_spk_on.get()), float(self.v_spk_thr.get()))
            except Exception:  # noqa: BLE001
                pass

    def _on_enroll(self) -> None:
        if not (self.pipeline and self.running):
            self._append("Запись голоса: сначала Старт, потом нажми в момент, когда говорит только стример", "err")
            return
        if self.pipeline.enrolling:
            self.pipeline.cancel_enroll()
            self.btn_enroll.configure(text="Записать голос (20с)")
            self._append("Запись голоса отменена", "status")
            return
        from tkinter import simpledialog
        name = simpledialog.askstring("Голос стримера", "Имя профиля (латиницей, без пробелов):",
                                      initialvalue="warabi", parent=self.root)
        if not name:
            return
        name = "".join(ch for ch in name.strip() if ch.isalnum() or ch in "-_") or "streamer"

        def done(path):
            self._events.put(("enrolled", path))

        if self.pipeline.start_enroll(name, on_done=done):
            self.btn_enroll.configure(text="Отменить запись")

    def _on_toggle_overlay(self) -> None:
        if self.pipeline and self.running:
            self.pipeline.toggle_overlay()

    def _on_recenter_overlay(self) -> None:
        if self.pipeline and self.running:
            self.pipeline.recenter_overlay()
            self._append("Оверлей возвращён на главный экран (снизу по центру)", "status")

    def _on_overlay_visibility(self, visible: bool) -> None:
        """Из GUI-потока (оверлей — Toplevel того же Tk): кнопка и лог показывают текущее состояние."""
        self.btn_ovl.configure(text="Оверлей: ВКЛ" if visible else "Оверлей: выкл")
        self._append("Оверлей показан (метка «● субтитры» в правом нижнем углу окна субтитров)" if visible
                     else "Оверлей спрятан", "status")

    def _refresh_overlay_button(self) -> None:
        on = self.overlay is not None and self.running
        self.btn_ovl.configure(state="normal" if on else "disabled",
                               text="Оверлей: ВКЛ" if (on and self.overlay.visible) else "Оверлей: выкл")
        self.btn_ovl_home.configure(state="normal" if on else "disabled")

    def _on_close(self) -> None:
        self._save_settings()
        if self.running and self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:  # noqa: BLE001
                pass
        self.root.destroy()

    # --------------------------------------------------------------- events
    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self._events.get_nowait()
                self._handle_event(kind, payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _handle_event(self, kind: str, payload) -> None:
        if kind == "segment":
            seg = payload
            m, s = divmod(int(seg.start_time), 60)
            parts = [(f"[{m:02d}:{s:02d}] ", "ts")]
            if seg.translation:
                parts += [(seg.translation + "\n", "tr"), ("        " + seg.text + "\n", "orig")]
            else:
                parts.append((seg.text + "\n", "tr"))
            self.logv.write(parts)
        elif kind == "status":
            if payload:
                self._append(payload, "status")
        elif kind == "started":
            self.running, self.starting = True, False
            self._set_status("Работает", ACCENT)
            self.btn_stop.configure(state="normal")
            for b in (self.btn_pause, self.btn_marker):
                b.configure(state="normal")
            self._refresh_overlay_button()
            self.lbl_live.configure(text="Сейчас: ждём речь…")
            if self._live_job is None:
                self._live_job = self.root.after(5000, self._live_tick)
        elif kind == "stopped":
            self.btn_enroll.configure(text="Записать голос (20с)")
            if self._live_job is not None:
                self.root.after_cancel(self._live_job)
                self._live_job = None
            p = self.pipeline
            if p is not None and getattr(p, "stats", None) is not None:
                self.lbl_live.configure(text="За сессию: " + p.stats.live_line())
            self.running, self.starting = False, False
            self.pipeline = None
            self._set_status("Остановлено", FG)
            self.btn_start.configure(state="normal")
            self.btn_pause.configure(text="Пауза")
            for b in (self.btn_stop, self.btn_pause, self.btn_marker, self.btn_ovl):
                b.configure(state="disabled")
        elif kind == "error":
            self.running, self.starting = False, False
            self.pipeline = None
            self._set_status("Ошибка", RED)
            self._append(str(payload), "err")
            self.btn_start.configure(state="normal")
            for b in (self.btn_stop, self.btn_pause, self.btn_marker, self.btn_ovl):
                b.configure(state="disabled")
        elif kind == "devices":
            self.cb_device["values"] = payload
            if self.v_device.get() not in payload:
                self.v_device.set(payload[0])
        elif kind == "gpu":
            self.lbl_gpu.configure(text=payload)
        elif kind == "enrolled":
            self.btn_enroll.configure(text="Записать голос (20с)")
            name = Path(str(payload)).stem
            self._refresh_profiles(name)
            self.v_spk_on.set(True)
            self._on_spk_change()
            self._append(f"Профиль «{name}» сохранён и включён. Пропуски чужих голосов — серым в логе", "status")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    # ДО создания Tk: иначе окна считаются в виртуальных пикселях основного экрана и промахиваются
    # мимо монитора с другим масштабом (см. dpi.py)
    from .dpi import enable_dpi_awareness
    enable_dpi_awareness()
    # pythonw (без консоли): sys.stdout/stderr = None, и любая библиотека, пишущая прогресс в stderr
    # (faster-whisper, huggingface, tqdm), падает с AttributeError. Направляем вывод в app_console.log
    if sys.stdout is None or sys.stderr is None:
        try:
            log = open("app_console.log", "a", encoding="utf-8", buffering=1)
        except Exception:  # noqa: BLE001
            log = open(os.devnull, "w")
        if sys.stdout is None:
            sys.stdout = log
        if sys.stderr is None:
            sys.stderr = log
    # Логи ошибок при запуске без консоли — в файл рядом с приложением
    try:
        App().run()
    except Exception:  # noqa: BLE001
        try:
            Path("app_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        raise


if __name__ == "__main__":
    main()
