"""Метрики как в eval_gboard_nwp_csv_dump: MRR, nDCG, hit@1/3/6 (точное совпадение)."""

import math
from typing import List, Tuple


def calc_metrics_legacy(predictions: List[str], target: str) -> Tuple[float, ...]:
    target_norm = target.strip().lower()
    preds_norm = [p.strip().lower() for p in predictions]

    rank = None
    for i, p in enumerate(preds_norm, start=1):
        if p == target_norm and p != "":
            rank = i
            break

    mrr3 = (1.0 / rank) if (rank and rank <= 3) else 0.0
    mrr5 = (1.0 / rank) if (rank and rank <= 5) else 0.0
    ndcg3 = (1.0 / math.log2(rank + 1)) if (rank and rank <= 3) else 0.0
    ndcg5 = (1.0 / math.log2(rank + 1)) if (rank and rank <= 5) else 0.0
    hit1 = 1.0 if rank and rank <= 1 else 0.0
    hit3 = 1.0 if rank and rank <= 3 else 0.0
    hit6 = 1.0 if rank and rank <= 6 else 0.0

    return mrr3, ndcg3, mrr5, ndcg5, hit1, hit3, hit6


LEGACY_METRIC_COLS = [
    "mrr@3",
    "ndcg@3",
    "mrr@5",
    "ndcg@5",
    "hit@1",
    "hit@3",
    "hit@6",
]
