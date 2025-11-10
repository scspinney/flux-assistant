# atomic/logic_ops.py
from __future__ import annotations
import pandas as pd

# Mark functions as atomic
def atomic(fn):
    fn.__atomic__ = True
    return fn

# ============================================================
# Leaf operations
# ============================================================

@atomic
def eq(table: pd.DataFrame, column: str, value):
    return table[column] == value

@atomic
def ne(table: pd.DataFrame, column: str, value):
    return table[column] != value

@atomic
def gt(table: pd.DataFrame, column: str, value):
    return table[column] > value

@atomic
def lt(table: pd.DataFrame, column: str, value):
    return table[column] < value

@atomic
def ge(table: pd.DataFrame, column: str, value):
    return table[column] >= value

@atomic
def le(table: pd.DataFrame, column: str, value):
    return table[column] <= value

@atomic
def isin(table: pd.DataFrame, column: str, values):
    return table[column].isin(values)

@atomic
def regex(table: pd.DataFrame, column: str, pattern: str):
    return table[column].str.contains(pattern, regex=True, na=False)

# ============================================================
# Composite boolean operators
# ============================================================

@atomic
def op_and(*masks):
    out = masks[0]
    for m in masks[1:]:
        out = out & m
    return out

@atomic
def op_or(*masks):
    out = masks[0]
    for m in masks[1:]:
        out = out | m
    return out

@atomic
def op_not(mask):
    return ~mask

# ============================================================
# Expression dispatcher
# ============================================================

@atomic
def expr_eval(table: pd.DataFrame, expr: dict):
    """
    Evaluate a structured JSON expression tree.
    Supported forms:
      {"gt": ["age", 10]}
      {"eq": ["sex", "F"]}
      {"and": [expr1, expr2, ...]}
      {"or":  [expr1, expr2]}
      {"not": expr}
      {"isin": ["site", ["MTL","CAL"]]}
    """
    if not isinstance(expr, dict):
        raise ValueError("expr must be dict")

    if len(expr) != 1:
        raise ValueError("expr must have exactly one key")

    op, args = next(iter(expr.items()))

    # Leaf ops with (column, value)
    leaf_ops = {
        "eq": eq,
        "ne": ne,
        "gt": gt,
        "lt": lt,
        "ge": ge,
        "le": le,
        "isin": isin,
        "regex": regex,
    }

    if op in leaf_ops:
        col, val = args
        return leaf_ops[op](table, col, val)

    # Composite ops
    if op == "and":
        masks = [expr_eval(table, sub) for sub in args]
        return op_and(*masks)

    if op == "or":
        masks = [expr_eval(table, sub) for sub in args]
        return op_or(*masks)

    if op == "not":
        return op_not(expr_eval(table, args))

    raise ValueError(f"Unsupported logical op: {op}")
