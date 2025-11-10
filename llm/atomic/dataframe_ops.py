from __future__ import annotations
import pandas as pd
from atomic.logic_ops import expr_eval

def atomic(fn):
    fn.__atomic__ = True
    return fn

@atomic
def select_columns(*, table: pd.DataFrame, columns: list):
    return table[columns].copy()

@atomic
def drop_columns(*, table: pd.DataFrame, columns: list):
    return table.drop(columns=columns).copy()

@atomic
def rename_columns(*, table: pd.DataFrame, mapping: dict):
    return table.rename(columns=mapping).copy()

@atomic
def filter_rows(*, table: pd.DataFrame, mask=None, expr=None):
    if expr is not None:
        mask = expr_eval(table, expr)
    if mask is None:
        raise ValueError("filter_rows requires 'mask' or 'expr'")
    return table[mask].copy()

@atomic
def sort_values(*, table: pd.DataFrame, by: str, ascending: bool = True):
    return table.sort_values(by=by, ascending=ascending).copy()

@atomic
def concat_tables(*, tables: list, axis: int = 0):
    return pd.concat(tables, axis=axis, ignore_index=True).copy()

@atomic
def join_tables(*, left: pd.DataFrame, right: pd.DataFrame, on: str, how: str = "left"):
    return left.merge(right, on=on, how=how).copy()

@atomic
def groupby_agg(*, table: pd.DataFrame, by: list, agg: dict):
    result = table.groupby(by).agg(agg)
    return result.reset_index().copy()

@atomic
def head(*, table: pd.DataFrame, n: int = 10):
    return table.head(n).copy()

@atomic
def describe(*, table: pd.DataFrame):
    return table.describe(include="all").reset_index().copy()

@atomic
def drop_na(*, table: pd.DataFrame):
    return table.dropna().copy()
