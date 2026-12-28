"""W3 PathVQA budget study. Steps count optimizer updates, starting at zero."""

from functools import partial
from math import ceil


STATIC = frozenset({"p20", "visual_s8", "visual_av10"})
DYNAMIC = frozenset({"question_context", "maps", "layer_condition",
                     "value_projection", "prefix_output"})
HOLD_END = {1230: 796, 1845: 816}


def multiplier(step, *, warmup, hold_end, total):
    if step < warmup:
        return step / warmup
    if step <= hold_end:
        return 1.0
    return max(0.0, (total - step) / (total - hold_end))


def group_schedule(names, total, variant):
    if total not in HOLD_END or variant not in ("A", "B"):
        raise ValueError(f"Unexpected W3 short schedule {variant} with {total} updates")
    if len(names) != len(STATIC | DYNAMIC) or set(names) != STATIC | DYNAMIC:
        raise ValueError(f"Unexpected W3 optimizer groups: {names}")
    warmup = ceil(total * 0.03)
    standard = dict(warmup=warmup, hold_end=warmup, total=total)
    delayed = dict(warmup=93, hold_end=HOLD_END[total], total=total)
    return {name: delayed if variant == "B" and name in DYNAMIC else standard
            for name in names}


def group_lambdas(schedule):
    return [partial(multiplier, **params) for params in schedule.values()]
