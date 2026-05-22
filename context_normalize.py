"""
Нормализация контекста под набор через IME (режим type): без тихих пропусков символов.

Политика (согласованная с бенчмарком):
- заглавные буквы → строчные;
- перевод строки / таб → пробел;
- ':' и ';' (в т.ч. U+FF1A / U+FF1B) → запятая + пробел ", ";
- кавычки и скобки → пробел (чтобы не слипать слова);
- длинное тире, тире-минус, многоточие → пробел;
- прочие разделители пробелов (Unicode Zs) → обычный пробел;
- символы вне набора «буквы + цифры + , . ! ? - + пробел» → пробел;
- схлопывание повторяющихся пробелов.

Целевое слово (next-word) не трогаем — только текст префикса для ввода.
"""

from __future__ import annotations

import re
import unicodedata


def _squash_unknown(t: str) -> str:
    out: list[str] = []
    for ch in t:
        if ch == " ":
            out.append(ch)
        elif ch.isdigit():
            out.append(ch)
        elif ch.isalpha():
            out.append(ch)
        elif ch in ",.!?-":
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def normalize_context_for_android_typing(s: str | None) -> str:
    if s is None:
        return ""
    t = str(s)
    if not t.strip():
        return ""

    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = t.lower()

    t = re.sub(r"[\n\t]+", " ", t)

    for a, b in (
        (":", ", "),
        (";", ", "),
        ("：", ", "),
        ("；", ", "),
    ):
        t = t.replace(a, b)

    bracket_quote = "\"'«»„“”‚‛‘’()[]{}"
    t = t.translate(str.maketrans({c: " " for c in bracket_quote}))

    for c in ("—", "–", "−", "―", "…", "‥"):
        t = t.replace(c, " ")

    def _space_cat(ch: str) -> str:
        if ch == " ":
            return " "
        if unicodedata.category(ch) == "Zs":
            return " "
        return ch

    t = "".join(_space_cat(c) for c in t)

    t = re.sub(r",\s*,+", ", ", t)
    t = re.sub(r" +", " ", t)

    t = _squash_unknown(t)
    t = re.sub(r" +", " ", t)
    return t.strip()
