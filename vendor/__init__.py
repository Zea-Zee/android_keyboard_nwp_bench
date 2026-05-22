"""Локальная копия kebbie.emulator (без зависимости от kebbie в venv)."""

from .emulator import (
    ANDROID,
    GBOARD,
    IOS,
    KEYBOARD_PACKAGE,
    YANDEX,
    Emulator,
)

__all__ = [
    "ANDROID",
    "GBOARD",
    "IOS",
    "KEYBOARD_PACKAGE",
    "YANDEX",
    "Emulator",
]
