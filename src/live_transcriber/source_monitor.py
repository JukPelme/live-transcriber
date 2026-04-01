"""Мониторинг активных аудио-источников через Windows Audio Session API (pycaw).

Определяет какие приложения сейчас воспроизводят звук.
Работает только на Windows.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class AudioSource:
    """Активный аудио-источник."""
    process_name: str   # "Discord.exe", "chrome.exe"
    display_name: str   # "Discord", "Chrome"
    pid: int
    volume: float       # 0.0 - 1.0


# Маппинг process name -> красивое имя
KNOWN_APPS = {
    "discord.exe": "Discord",
    "discordcanary.exe": "Discord",
    "discordptb.exe": "Discord",
    "discorddevelopment.exe": "Discord",
    "chrome.exe": "Chrome",
    "firefox.exe": "Firefox",
    "msedge.exe": "Edge",
    "opera.exe": "Opera",
    "brave.exe": "Brave",
    "yandex.exe": "Yandex",
    "spotify.exe": "Spotify",
    "telegram.exe": "Telegram",
    "teams.exe": "Teams",
    "zoom.exe": "Zoom",
    "slack.exe": "Slack",
    "vlc.exe": "VLC",
    "wmplayer.exe": "WMP",
    "foobar2000.exe": "Foobar",
    "aimp.exe": "AIMP",
    "obs64.exe": "OBS",
    "obs32.exe": "OBS",
    "steamwebhelper.exe": "Steam",
    "skype.exe": "Skype",
}


# Процессы которые держат аудио-сессию но не являются источником звука
IGNORED_PROCESSES = {
    "nvcontainer.exe",      # NVIDIA Container
    "nvidia share.exe",     # NVIDIA Share
    "nvsphelper64.exe",     # NVIDIA helper
    "steamwebhelper.exe",   # Steam (фоновая сессия)
    "steam.exe",             # Steam client
    "searchhost.exe",       # Windows Search
    "runtimebroker.exe",    # Windows Runtime
    "svchost.exe",          # System
    "audiodg.exe",          # Windows Audio Device Graph
    "systemsettings.exe",   # Settings
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "explorer.exe",         # Explorer
    "gamebar.exe",
    "gamebarpresencewriter.exe",
    "razer synapse 3.exe",
    "razer synapse service.exe",
    "corsair.service.cpuidplugin.exe",
    "icue.exe",
}


def _get_display_name(process_name: str) -> str:
    """Возвращает красивое имя приложения."""
    key = process_name.lower()
    if key in KNOWN_APPS:
        return KNOWN_APPS[key]
    name = process_name.rsplit(".", 1)[0]
    return name.capitalize() if name else process_name


class SourceMonitor:
    """Мониторит какие приложения воспроизводят аудио.

    Опрашивает Windows Audio Sessions каждые poll_interval секунд.
    Потокобезопасен.
    """

    def __init__(self, poll_interval: float = 1.0):
        self.poll_interval = poll_interval
        self._active_sources: dict[int, AudioSource] = {}
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Запускает фоновый мониторинг."""
        if sys.platform != "win32":
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="source-monitor"
        )
        self._thread.start()

    def stop(self) -> None:
        """Останавливает мониторинг."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def get_active_sources(self) -> list[AudioSource]:
        """Возвращает список приложений, которые сейчас воспроизводят звук."""
        with self._lock:
            return list(self._active_sources.values())

    def get_active_source_label(self) -> str:
        """Возвращает метку активного источника.

        Примеры: "Discord", "Chrome", "Discord+Chrome", ""
        """
        sources = self.get_active_sources()
        if not sources:
            return ""

        sources.sort(key=lambda s: s.volume, reverse=True)
        meaningful = [s for s in sources if s.volume > 0.01]
        if not meaningful:
            return ""

        names = [s.display_name for s in meaningful]
        seen = set()
        unique = []
        for n in names:
            if n not in seen:
                seen.add(n)
                unique.append(n)

        return "+".join(unique[:3])

    def _poll_loop(self) -> None:
        """Основной цикл опроса аудио-сессий."""
        while self._running:
            try:
                self._update_sources()
            except Exception:
                pass
            time.sleep(self.poll_interval)

    def _update_sources(self) -> None:
        """Опрашивает текущие аудио-сессии Windows."""
        try:
            from pycaw.pycaw import AudioUtilities, ISimpleAudioVolume
            from comtypes import CoInitialize, CoUninitialize

            CoInitialize()
            try:
                sessions = AudioUtilities.GetAllSessions()
                new_sources: dict[int, AudioSource] = {}

                for session in sessions:
                    try:
                        if session.Process is None:
                            continue

                        pid = session.Process.pid
                        pname = session.Process.name()

                        # Пропускаем системные/фоновые процессы
                        if pname.lower() in IGNORED_PROCESSES:
                            continue

                        volume_interface = session._ctl.QueryInterface(ISimpleAudioVolume)
                        volume = volume_interface.GetMasterVolume()
                        mute = volume_interface.GetMute()

                        if mute:
                            continue

                        new_sources[pid] = AudioSource(
                            process_name=pname,
                            display_name=_get_display_name(pname),
                            pid=pid,
                            volume=volume,
                        )
                    except Exception:
                        continue

                with self._lock:
                    self._active_sources = new_sources
            finally:
                CoUninitialize()

        except ImportError:
            self._running = False
