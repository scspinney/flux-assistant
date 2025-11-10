from __future__ import annotations
import pandas as pd

def atomic(fn):
    fn.__atomic__ = True
    return fn

@atomic
def series_mean(*, series: pd.Series):
    return float(series.mean())

@atomic
def series_std(*, series: pd.Series):
    return float(series.std())

@atomic
def series_sum(*, series: pd.Series):
    return float(series.sum())

@atomic
def series_min(*, series: pd.Series):
    return float(series.min())

@atomic
def series_max(*, series: pd.Series):
    return float(series.max())

@atomic
def series_corr(*, series1: pd.Series, series2: pd.Series):
    return float(series1.corr(series2))

@atomic
def scalar_add(*, a, b):
    return a + b

@atomic
def scalar_multiply(*, a, b):
    return a * b
