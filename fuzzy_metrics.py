"""Скопировано из stage_2/code/evaluation/metrics/fuzzy_metrics.py для автономности."""

import numpy as np

COST_ADJACENT = 0.4
COST_ADJACENT_DIAG = 0.5
COST_NEIGHBOR_2 = 0.8
COST_DEFAULT = 1.0


def build_keyboard_graph():
    rows = [
        "йцукенгшщзхъ",
        "фывапролджэ",
        "ячсмитьбю",
    ]
    coords = {}
    for y, row in enumerate(rows):
        offset = y * 0.5
        for x, char in enumerate(row):
            coords[char] = (x + offset, y)
    return coords


def create_cost_dict(coords):
    substitute_costs = {}
    coords["ё"] = (-1.0, -1.0)
    for char1, (x1, y1) in coords.items():
        for char2, (x2, y2) in coords.items():
            if char1 == char2:
                continue
            dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            if dist <= 1.05:
                cost = COST_ADJACENT
            elif dist <= 1.2:
                cost = COST_ADJACENT_DIAG
            elif dist <= 2.1:
                cost = COST_NEIGHBOR_2
            else:
                cost = COST_DEFAULT
            if cost < 1.0:
                substitute_costs[(char1, char2)] = cost
    return substitute_costs


coords = build_keyboard_graph()
SUBSTITUTE_COSTS = create_cost_dict(coords)


def weighted_damerau_levenshtein(
    s1: str, s2: str, substitute_costs: dict, transpose_cost: float = 0.2
) -> float:
    len1, len2 = len(s1), len(s2)
    dp = [[0.0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = float(i)
    for j in range(len2 + 1):
        dp[0][j] = float(j)
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            char1 = s1[i - 1]
            char2 = s2[j - 1]
            if char1 == char2:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                del_cost = dp[i - 1][j] + 1.0
                ins_cost = dp[i][j - 1] + 1.0
                sub_cost_val = substitute_costs.get((char1, char2), 1.0)
                sub_cost = dp[i - 1][j - 1] + sub_cost_val
                dp[i][j] = min(del_cost, ins_cost, sub_cost)
            if i > 1 and j > 1 and s1[i - 1] == s2[j - 2] and s1[i - 2] == s2[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + transpose_cost)
    return dp[len1][len2]


def get_max_cost_for_length(length: int) -> float:
    if length <= 2:
        return 0.41
    if length <= 4:
        return 0.81
    if length <= 6:
        return 1.61
    extra = ((length - 6) // 2) * 0.4
    return 1.61 + extra


def is_fuzzy_hit(pred: str, target: str) -> bool:
    if not pred or not target:
        return False
    if pred == target:
        return True
    cost = weighted_damerau_levenshtein(
        pred.lower(), target.lower(), substitute_costs=SUBSTITUTE_COSTS, transpose_cost=0.2
    )
    max_cost = get_max_cost_for_length(len(target))
    return cost <= max_cost
