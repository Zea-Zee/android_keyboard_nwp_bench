"""
Готовит CSV для run_benchmark.py: колонки context и next-word.

Исходный формат (как test_5.csv): user_id, context, target
Выход: при необходимости user_id + context + next-word (target переименовывается).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description="Конвертация датасета в формат context / next-word.")
    p.add_argument("input_csv", type=Path)
    p.add_argument("output_csv", type=Path)
    p.add_argument(
        "--keep-user-id",
        action="store_true",
        help="Сохранить колонку user_id в выходном файле (если есть).",
    )
    args = p.parse_args()

    df = pd.read_csv(args.input_csv)
    if "target" in df.columns and "next-word" not in df.columns:
        df = df.rename(columns={"target": "next-word"})
    if "next-word" not in df.columns:
        raise ValueError("Нужна колонка target или next-word.")

    cols: list[str] = []
    if args.keep_user_id and "user_id" in df.columns:
        cols.append("user_id")
    cols.extend(["context", "next-word"])
    cols = [c for c in cols if c in df.columns]
    df[cols].to_csv(args.output_csv, index=False)
    print(f"Записано {len(df)} строк: {args.output_csv}")


if __name__ == "__main__":
    main()
