"""
Оценка NWP на Android-клавиатуре по CSV (локальный vendor эмулятора, без kebbie из venv).

Запуск из каталога android_keyboard_nwp_bench:
  python run_benchmark.py -C path/to.csv --keyboard gboard
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from colorama import Fore, Style
from selenium.common.exceptions import WebDriverException
from tqdm import tqdm

from context_normalize import normalize_context_for_android_typing
from metrics_hf import HF_METRIC_COLS, calculate_metrics_hf
from metrics_legacy import LEGACY_METRIC_COLS, calc_metrics_legacy
from suggestions import get_suggestions_with_retry
from vendor.emulator import ANDROID, GBOARD, Emulator, YANDEX

DEFAULT_TYPING_DELAY = 0.05
DEFAULT_SAMPLE_RETRIES = 3

OUTPUT_PATHS = {
    GBOARD: Path("inference_results_gboard.csv"),
    YANDEX: Path("inference_results_yandex.csv"),
}
MODEL_NAMES = {
    GBOARD: "GBoard",
    YANDEX: "YandexKeyboard",
}

HIT_OK = "✅"
HIT_MISS = "❌"


def hit_emoji_exact_in_top6(preds: List[str], target: str) -> str:
    """Точное совпадение с target (без регистра, trim) в pred_1..pred_6."""
    t = (target or "").strip().lower()
    if not t:
        return HIT_MISS
    for p in (preds or [])[:6]:
        if p and (p.strip().lower() == t):
            return HIT_OK
    return HIT_MISS


def _result_columns_ordered(
    df: pd.DataFrame,
    target_col: str,
    metric_cols: List[str],
    has_user: bool,
) -> List[str]:
    preds = [c for c in df.columns if re.match(r"^pred_\d+$", str(c))]
    preds_sorted = sorted(preds, key=lambda x: int(str(x).split("_")[1]))

    front: List[str] = []
    if has_user and "user_id" in df.columns:
        front.append("user_id")
    for c in ("context", target_col, "hit"):
        if c in df.columns:
            front.append(c)
    rest = [c for c in df.columns if c not in front]
    mid = preds_sorted + [c for c in ("example_time_sec",) if c in df.columns]
    tail_order = mid + [c for c in metric_cols if c in rest] + ["model_name"]
    ordered = front + [c for c in tail_order if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return ordered + extra


def _write_results_csv(df: pd.DataFrame, path: Path, target_col: str, metric_cols: List[str], has_user: bool) -> None:
    cols = _result_columns_ordered(df, target_col, metric_cols, has_user)
    out = df[[c for c in cols if c in df.columns]]
    out.to_csv(path, index=False, encoding="utf-8-sig")


def _build_summary_row(df: pd.DataFrame, metric_cols: List[str], model_name: str, metrics_mode: str) -> Dict[str, Any]:
    if not metric_cols or metric_cols[0] not in df.columns:
        return {}
    mask = df[metric_cols[0]].notna()
    n = int(mask.sum())
    row: Dict[str, Any] = {
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_evaluated": n,
        "model_name": model_name,
        "metrics_mode": metrics_mode,
    }
    sub = df.loc[mask]
    for col in metric_cols:
        if col in sub.columns:
            row[f"mean_{col}"] = float(pd.to_numeric(sub[col], errors="coerce").mean())
    if n > 0 and "hit" in sub.columns:
        ok = (sub["hit"] == HIT_OK).sum()
        row["mean_hit_rate_exact_top6"] = float(ok) / float(n)
    if n > 0 and "example_time_sec" in sub.columns:
        row["mean_example_time_sec"] = float(pd.to_numeric(sub["example_time_sec"], errors="coerce").mean())
    return row


def _maybe_write_summary(
    summary_path: Path,
    df: pd.DataFrame,
    metric_cols: List[str],
    model_name: str,
    metrics_mode: str,
) -> None:
    row = _build_summary_row(df, metric_cols, model_name, metrics_mode)
    if not row:
        return
    s_df = pd.DataFrame([row])
    s_df.to_csv(summary_path, index=False, encoding="utf-8-sig")


def _should_checkpoint(pos: int, total: int, save_every: int) -> bool:
    if save_every <= 1:
        return True
    if pos == total:
        return True
    return pos % save_every == 0


def ctx_for_model(context) -> str:
    if context is None or (isinstance(context, float) and pd.isna(context)):
        c = ""
    else:
        c = str(context)
    if not c or c.endswith(" "):
        return c
    return c + " "


def _cell_str(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and pd.isna(val):
        return ""
    return str(val)


def typing_context(val, *, normalize_for_type: bool) -> str:
    """Контекст для ввода в поле: опционально нормализация под IME, затем хвостовой пробел как в старом скрипте."""
    raw = _cell_str(val)
    if normalize_for_type:
        raw = normalize_context_for_android_typing(raw)
    return ctx_for_model(raw)


def build_android_emulator(keyboard: str, typing_speed: float = 1.0, input_mode: str = "type") -> Emulator:
    devices = Emulator.get_android_devices()
    if not devices:
        raise RuntimeError("Нет доступных Android-устройств (adb devices вернул пустой список).")
    device = devices[0]
    delay = DEFAULT_TYPING_DELAY / max(0.01, typing_speed)
    return Emulator(
        platform=ANDROID,
        keyboard=keyboard,
        device=device,
        get_layout=(input_mode == "type"),
        typing_delay=delay,
    )


def is_transient_webdriver_error(err: Exception) -> bool:
    msg = str(err).lower()
    needles = (
        "socket hang up",
        "could not proxy command to the remote server",
        "instrumentation process is not running",
        "cannot be proxied to uiautomator2",
        "invalidcontexterror",
        "uiautomator2 server",
        "instrumentation process",
    )
    return any(n in msg for n in needles)


def restart_emulator(emulator: Emulator, keyboard: str, typing_speed: float, input_mode: str) -> Emulator:
    try:
        emulator.driver.quit()
    except Exception:
        pass
    return build_android_emulator(keyboard=keyboard, typing_speed=typing_speed, input_mode=input_mode)


def set_field_to_context(
    emulator: Emulator,
    C: str,
    input_mode: str,
    incremental: bool,
    accumulated: str,
) -> str:
    """Приводит поле ввода к контексту C; возвращает новое значение accumulated (логический текст)."""
    if not incremental:
        if input_mode == "paste":
            emulator.paste("")
            emulator.paste(C)
        else:
            emulator.paste("")
            for ch in C:
                emulator.type_characters(ch)
        return C

    if C == accumulated:
        return accumulated

    if accumulated != "" and C.startswith(accumulated):
        suffix = C[len(accumulated) :]
        if input_mode == "paste":
            emulator.paste(C)
        else:
            for ch in suffix:
                emulator.type_characters(ch)
        return C

    if input_mode == "paste":
        emulator.paste(C)
    else:
        emulator.paste("")
        for ch in C:
            emulator.type_characters(ch)
    return C


def advance_to_next_context(
    emulator: Emulator,
    C: str,
    C_next: Optional[str],
    input_mode: str,
    incremental: bool,
) -> None:
    """После примера: довести поле до контекста следующей строки (как будто ввели target)."""
    if not incremental or C_next is None:
        return
    if C_next.startswith(C):
        delta = C_next[len(C) :]
        if not delta:
            return
        if input_mode == "paste":
            emulator.paste(C_next)
        else:
            for ch in delta:
                emulator.type_characters(ch)
        return
    if input_mode == "paste":
        emulator.paste(C_next)
    else:
        emulator.paste("")
        for ch in C_next:
            emulator.type_characters(ch)


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка Android NWP по CSV (context / next-word).")
    parser.add_argument(
        "-N",
        "--max-samples",
        type=int,
        default=None,
        help="Максимум примеров (по умолчанию все).",
    )
    parser.add_argument(
        "-C",
        "--csv",
        type=Path,
        required=True,
        help="CSV с колонками context и next-word (или target).",
    )
    parser.add_argument(
        "-O",
        "--output",
        type=Path,
        default=None,
        help="Выходной CSV (по умолчанию inference_results_<keyboard>.csv).",
    )
    parser.add_argument(
        "-S",
        "--typing-speed",
        type=float,
        default=1.0,
        help="Множитель скорости набора (1.0 = базовая задержка).",
    )
    parser.add_argument(
        "-K",
        "--keyboard",
        type=str,
        choices=[GBOARD, YANDEX],
        default=GBOARD,
    )
    parser.add_argument(
        "-I",
        "--input-mode",
        type=str,
        choices=["type", "paste"],
        default="type",
    )
    parser.add_argument(
        "--sample-retries",
        type=int,
        default=DEFAULT_SAMPLE_RETRIES,
    )
    parser.add_argument(
        "--resume-from-output",
        action="store_true",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Не сбрасывать поле между шагами: наращивать контекст; пустой context = новое предложение.",
    )
    parser.add_argument(
        "--no-reset-on-user-change",
        action="store_true",
        help="Не очищать поле при смене user_id (по умолчанию при смене user_id — сброс).",
    )
    parser.add_argument(
        "--strict-next-context",
        action="store_true",
        help="Падать, если контекст следующей строки не продолжает текущий (после нормализации).",
    )
    parser.add_argument(
        "--suggestion-wait",
        type=float,
        default=0.0,
        metavar="SEC",
        help="Пауза перед чтением page_source (иногда помогает Yandex/первый кадр). По умолчанию 0.",
    )
    parser.add_argument(
        "--no-context-normalize",
        action="store_true",
        help="Не нормализовать контекст (регистр/пунктуация/непечатаемые) перед type — как раньше.",
    )
    parser.add_argument(
        "--metrics",
        choices=["legacy", "hf"],
        default="legacy",
        help="legacy: MRR/nDCG/hit@1/3/6; hf: как Evaluator stage_2 (hit@k, fuzzy, MRR на pred_1..5).",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        metavar="N",
        help="Сохранять results CSV и summary каждые N обработанных примеров (и всегда в конце). По умолчанию 1.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="CSV со средними метриками (по умолчанию рядом с -O: <stem>_summary.csv).",
    )
    args = parser.parse_args()

    if args.save_every < 1:
        print("--save-every должен быть >= 1", file=sys.stderr)
        sys.exit(1)

    if args.csv.parent != Path() and not args.csv.is_file():
        print(f"Файл не найден: {args.csv}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output if args.output is not None else OUTPUT_PATHS[args.keyboard]
    summary_path = (
        args.summary_output
        if args.summary_output is not None
        else output_path.parent / f"{output_path.stem}_summary.csv"
    )
    model_name = MODEL_NAMES[args.keyboard]
    reset_on_user_change = not args.no_reset_on_user_change
    normalize_ctx = not args.no_context_normalize

    print(f"Загружаю {args.csv} ...")
    df = pd.read_csv(args.csv)
    if "context" not in df.columns:
        raise ValueError("Нужна колонка context.")
    if "next-word" not in df.columns:
        if "target" in df.columns:
            df = df.rename(columns={"target": "next-word"})
        else:
            raise ValueError("Нужна колонка next-word или target.")

    target_col = "next-word"
    has_user = "user_id" in df.columns

    for i in range(1, 7):
        if f"pred_{i}" not in df.columns:
            df[f"pred_{i}"] = None

    for col in ("hit", "example_time_sec"):
        if col not in df.columns:
            df[col] = None

    if args.metrics == "legacy":
        metric_cols = list(LEGACY_METRIC_COLS)
    else:
        metric_cols = list(HF_METRIC_COLS)

    for col in metric_cols + ["model_name"]:
        if col not in df.columns:
            df[col] = None

    if args.max_samples is not None:
        df = df.iloc[: args.max_samples].copy()

    if args.resume_from_output and output_path.exists():
        print(f"Resume: {output_path} ...")
        prev = pd.read_csv(output_path)
        n_copy = min(len(df), len(prev))
        common_cols = [c for c in df.columns if c in prev.columns]
        for col in common_cols:
            df.loc[df.index[:n_copy], col] = prev.loc[prev.index[:n_copy], col].values

    completed_mask = df[metric_cols[0]].notna()
    for c in metric_cols[1:]:
        completed_mask &= df[c].notna()
    pending_indices = list(df.index[~completed_mask])

    emulator: Optional[Emulator] = None
    if not pending_indices:
        print("Все строки уже посчитаны.")
    else:
        print(f"Создаю эмулятор для {model_name} ...")
        emulator = build_android_emulator(
            keyboard=args.keyboard,
            typing_speed=args.typing_speed,
            input_mode=args.input_mode,
        )
        print("Убедитесь, что выбрана русская раскладка клавиатуры.")

    index_to_iloc = {idx: i for i, idx in enumerate(df.index)}
    accumulated = ""
    prev_user: Optional[object] = None

    for pos, row_idx in enumerate(tqdm(pending_indices, desc="Примеры", unit="пример"), start=1):
        row = df.loc[row_idx]
        C = typing_context(row["context"], normalize_for_type=normalize_ctx)
        target = str(row[target_col]) if not pd.isna(row[target_col]) else ""
        t_example0 = time.perf_counter()

        assert emulator is not None

        if has_user:
            uid = row["user_id"]
            if reset_on_user_change and prev_user is not None and uid != prev_user:
                emulator.paste("")
                accumulated = ""
            prev_user = uid

        new_sentence = C == ""
        if new_sentence and args.incremental:
            emulator.paste("")
            accumulated = ""

        iloc = index_to_iloc[row_idx]
        if args.strict_next_context and iloc + 1 < len(df):
            C_next_raw = df.iloc[iloc + 1]["context"]
            C_next_chk = typing_context(C_next_raw, normalize_for_type=normalize_ctx)
            if C_next_chk != "" and not C_next_chk.startswith(C):
                raise RuntimeError(
                    f"Строка {row_idx}: следующий контекст не продолжает текущий.\n"
                    f"  C={C!r}\n  C_next={C_next_chk!r}"
                )

        preds = None
        for attempt in range(max(1, args.sample_retries)):
            try:
                accumulated = set_field_to_context(
                    emulator,
                    C,
                    args.input_mode,
                    args.incremental,
                    accumulated,
                )
                if args.suggestion_wait > 0:
                    time.sleep(args.suggestion_wait)
                preds = get_suggestions_with_retry(emulator, keyboard=args.keyboard)
                break
            except WebDriverException as e:
                if is_transient_webdriver_error(e) and attempt < max(1, args.sample_retries) - 1:
                    wait_sec = min(8.0, 2.0 * (attempt + 1))
                    print(
                        Fore.YELLOW
                        + f"[WARN] WebDriver transient {pos}/{len(pending_indices)}: {e}. "
                        + f"Перезапуск эмулятора, попытка {attempt + 2}."
                        + Style.RESET_ALL
                    )
                    time.sleep(wait_sec)
                    emulator = restart_emulator(
                        emulator=emulator,
                        keyboard=args.keyboard,
                        typing_speed=args.typing_speed,
                        input_mode=args.input_mode,
                    )
                    accumulated = set_field_to_context(
                        emulator,
                        C,
                        args.input_mode,
                        False,
                        "",
                    )
                    continue
                raise

        if preds is None:
            raise RuntimeError("Не удалось получить подсказки.")

        if not any(p.strip() for p in preds):
            print(
                Fore.RED
                + f"[WARN] Пустые подсказки {pos}/{len(pending_indices)}."
                + Style.RESET_ALL
            )

        preds = preds[:6] + [""] * max(0, 6 - len(preds))
        for j, p in enumerate(preds, start=1):
            df.at[row_idx, f"pred_{j}"] = p

        df.at[row_idx, "hit"] = hit_emoji_exact_in_top6(preds, target)

        if args.metrics == "legacy":
            mrr3, ndcg3, mrr5, ndcg5, hit1, hit3, hit6 = calc_metrics_legacy(preds, target)
            df.at[row_idx, "mrr@3"] = mrr3
            df.at[row_idx, "ndcg@3"] = ndcg3
            df.at[row_idx, "mrr@5"] = mrr5
            df.at[row_idx, "ndcg@5"] = ndcg5
            df.at[row_idx, "hit@1"] = hit1
            df.at[row_idx, "hit@3"] = hit3
            df.at[row_idx, "hit@6"] = hit6
            print(
                f"Метрики (legacy): MRR@3={mrr3:.4f} nDCG@3={ndcg3:.4f} hit@1={hit1:.0f} "
                f"hit@6={hit6:.0f}  target={target!r}"
            )
        else:
            h1, h3, h5, m3, m5, fh1, fh3, fh5, fm3, fm5 = calculate_metrics_hf(preds, target)
            df.at[row_idx, "hit@1"] = h1
            df.at[row_idx, "hit@3"] = h3
            df.at[row_idx, "hit@5"] = h5
            df.at[row_idx, "mrr@3"] = m3
            df.at[row_idx, "mrr@5"] = m5
            df.at[row_idx, "fhit@1"] = fh1
            df.at[row_idx, "fhit@3"] = fh3
            df.at[row_idx, "fhit@5"] = fh5
            df.at[row_idx, "fmrr@3"] = fm3
            df.at[row_idx, "fmrr@5"] = fm5
            print(
                f"Метрики (hf): hit@1={h1:.0f} hit@5={h5:.0f} fhit@5={fh5:.0f} "
                f"mrr@5={m5:.4f}  target={target!r}"
            )

        df.at[row_idx, "model_name"] = model_name
        print("Подсказки:", [p for p in preds if p.strip()] or "(пусто)")

        C_next: Optional[str] = None
        if iloc + 1 < len(df):
            C_next = typing_context(df.iloc[iloc + 1]["context"], normalize_for_type=normalize_ctx)
        advance_to_next_context(emulator, C, C_next, args.input_mode, args.incremental)
        if C_next is not None:
            accumulated = C_next
        elif args.incremental:
            accumulated = C

        df.at[row_idx, "example_time_sec"] = round(time.perf_counter() - t_example0, 3)

        if _should_checkpoint(pos, len(pending_indices), args.save_every):
            _write_results_csv(df, output_path, target_col, metric_cols, has_user)
            _maybe_write_summary(summary_path, df, metric_cols, model_name, args.metrics)

    if pending_indices:
        try:
            emulator.driver.quit()
        except Exception:
            pass

    print(f"\nСредние по {model_name} ({args.metrics}):")
    for col in metric_cols:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            print(f"  {col}: {float(np.nanmean(s.values)):.4f}")

    _write_results_csv(df, output_path, target_col, metric_cols, has_user)
    _maybe_write_summary(summary_path, df, metric_cols, model_name, args.metrics)
    print(f"Готово: {output_path}")
    print(f"Сводка: {summary_path}")


if __name__ == "__main__":
    main()
