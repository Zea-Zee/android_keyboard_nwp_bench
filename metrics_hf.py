"""Метрики как в stage_2 Evaluator: exact + fuzzy hit@k / MRR (pred_1..pred_5)."""

from typing import List, Tuple

from fuzzy_metrics import is_fuzzy_hit


def calculate_metrics_hf(predictions: List[str], target: str) -> Tuple[float, ...]:
    """hit@1,3,5, mrr@3,5, fhit@1,3,5, fmrr@3,5 — на первых 5 кандидатах."""
    preds = (predictions or [])[:5]
    t = (target or "").lower()

    exact_rank = None
    for i, pred in enumerate(preds, 1):
        if (pred or "").lower() == t:
            exact_rank = i
            break

    fuzzy_rank = None
    for i, pred in enumerate(preds, 1):
        if is_fuzzy_hit(pred or "", t):
            fuzzy_rank = i
            break

    hit1 = 1.0 if exact_rank is not None and exact_rank <= 1 else 0.0
    hit3 = 1.0 if exact_rank is not None and exact_rank <= 3 else 0.0
    hit5 = 1.0 if exact_rank is not None and exact_rank <= 5 else 0.0
    mrr3 = 1.0 / exact_rank if exact_rank is not None and exact_rank <= 3 else 0.0
    mrr5 = 1.0 / exact_rank if exact_rank is not None and exact_rank <= 5 else 0.0

    fhit1 = 1.0 if fuzzy_rank is not None and fuzzy_rank <= 1 else 0.0
    fhit3 = 1.0 if fuzzy_rank is not None and fuzzy_rank <= 3 else 0.0
    fhit5 = 1.0 if fuzzy_rank is not None and fuzzy_rank <= 5 else 0.0
    fmrr3 = 1.0 / fuzzy_rank if fuzzy_rank is not None and fuzzy_rank <= 3 else 0.0
    fmrr5 = 1.0 / fuzzy_rank if fuzzy_rank is not None and fuzzy_rank <= 5 else 0.0

    return hit1, hit3, hit5, mrr3, mrr5, fhit1, fhit3, fhit5, fmrr3, fmrr5


HF_METRIC_COLS = [
    "hit@1",
    "hit@3",
    "hit@5",
    "mrr@3",
    "mrr@5",
    "fhit@1",
    "fhit@3",
    "fhit@5",
    "fmrr@3",
    "fmrr@5",
]
