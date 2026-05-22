"""Парсинг полосы подсказок GBoard / Yandex из page_source (как в eval_gboard_nwp_csv_dump)."""

import html
import re
import time
from typing import List

from selenium.common.exceptions import WebDriverException

from vendor.emulator import CONTENT_TO_IGNORE, GBOARD, KEYBOARD_PACKAGE, YANDEX, Emulator

# Части content-desc тулбара / меню GBoard (RU+EN), не полоса слов
_GBOARD_DESC_JUNK_SUBSTR = (
    "клавиатура с",
    "клавиатура стикер",
    "клавиатура с gif",
    "буфер обмена",
    "настройки темы",
    "настройки тем",
    "стикеров",
    "gif-изображ",
    "изображениями",
    "clipboard",
    "paste item",
    "switch input",
    "emoji categor",
    "microphone",
    "voice input",
    "search document",
    "next locale",
    "paintpalette",
    "gearshape",
)

_GBOARD_MAX_SUGGEST_LEN = 40


def _is_gboard_junk_suggestion(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if len(t) > _GBOARD_MAX_SUGGEST_LEN:
        return True
    low = t.lower()
    for ign in CONTENT_TO_IGNORE:
        ig = ign.strip().lower()
        if not ig:
            continue
        if ig == low or ig in low or low in ig:
            return True
    for sub in _GBOARD_DESC_JUNK_SUBSTR:
        if sub in low:
            return True
    return False


def get_gboard_suggestions(emulator: Emulator) -> List[str]:
    suggestions: List[str] = []
    sections = [
        data
        for data in emulator.driver.page_source.split("<android.widget.FrameLayout")
        if KEYBOARD_PACKAGE[GBOARD] in data or "com.google.android.inputmethod" in data
    ]
    for section in sections:
        if "content-desc" in section and "resource-id" not in section and 'long-clickable="true"' in section:
            m = re.search(r'content\-desc="([^"]*)"', section)
            if m:
                content = m.group(1)
                emoji = re.match(r"emoji (&[^;]+;)", content)
                raw = html.unescape(emoji[1]) if emoji else content
                if not _is_gboard_junk_suggestion(raw):
                    suggestions.append(raw)

    if len(suggestions) >= 3:
        center_left_right = suggestions[:3]
        ordered_top = [center_left_right[1], center_left_right[0], center_left_right[2]]
        return ordered_top + suggestions[3:]

    return suggestions


def _yandex_kb_suggest_strip(page_source: str, pkg: str) -> List[str]:
    """Полоса kb_suggest_* (классическая вёрстка эмулятора / часть сборок)."""
    left, center, right = "", "", ""
    suggestions_section = ""
    for s in page_source.split("android.widget.LinearLayout"):
        if f"{pkg}:id/kb_suggest_suggestions_container" in s:
            suggestions_section = s
            break
    if not suggestions_section:
        return []
    for line in suggestions_section.split("\n"):
        if "kb_suggest_left_suggestion" in line:
            m = re.search(r'content\-desc="([^"]*)"', line)
            if m:
                left = html.unescape(m.group(1)).strip()
        elif "kb_suggest_center_suggestion" in line:
            m = re.search(r'content\-desc="([^"]*)"', line)
            if m:
                center = html.unescape(m.group(1)).strip()
        elif "kb_suggest_right_suggestion" in line:
            m = re.search(r'content\-desc="([^"]*)"', line)
            if m:
                right = html.unescape(m.group(1)).strip()
    ordered = [center, left, right]
    return [s for s in ordered if s]


def _yandex_drawable_suggest_strip(page_source: str, pkg: str) -> List[str]:
    """Контейнер drawable_suggest_container: сначала строки с javaClass, иначе любые content-desc."""
    marker = f"{pkg}:id/drawable_suggest_container"
    if marker not in page_source:
        return []
    try:
        section = page_source.split(marker, 1)[1].split("</android.view.View>", 1)[0]
    except IndexError:
        return []

    strict: List[str] = []
    for line in section.split("\n"):
        if "<javaClass" in line:
            m = re.search(r'content\-desc="([^"]*)"', line)
            if m:
                t = html.unescape(m.group(1)).strip()
                if t:
                    strict.append(t)
    if strict:
        return strict

    broad: List[str] = []
    for m in re.finditer(r'content\-desc="([^"]*)"', section):
        t = html.unescape(m.group(1)).strip()
        if not t or len(t) > 120:
            continue
        broad.append(t)
    seen: set[str] = set()
    out: List[str] = []
    for s in broad:
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out[:8]


def get_yandex_suggestions(emulator: Emulator) -> List[str]:
    """Yandex: не использовать «<javaClass в любом месте экрана» как выбор ветки — это ломает пустой контекст.

    Порядок: kb_suggest_* → drawable_suggest_container (строгий → широкий). Так видимые подсказки
    не отбрасываются из‑за другого тега в той же иерархии.
    """
    page_source = emulator.driver.page_source
    pkg = KEYBOARD_PACKAGE[YANDEX]

    kb = _yandex_kb_suggest_strip(page_source, pkg)
    if kb:
        return kb

    return _yandex_drawable_suggest_strip(page_source, pkg)


def get_suggestions_with_retry(
    emulator: Emulator,
    keyboard: str,
    max_attempts: int = 3,
    delay_sec: float = 2.0,
) -> List[str]:
    last_err = None
    for attempt in range(max_attempts):
        try:
            if keyboard == GBOARD:
                return get_gboard_suggestions(emulator)
            if keyboard == YANDEX:
                return get_yandex_suggestions(emulator)
            raise ValueError(f"Неподдерживаемая клавиатура: {keyboard}")
        except WebDriverException as e:
            last_err = e
            if attempt < max_attempts - 1:
                time.sleep(delay_sec)
    raise last_err
