# atomic/plots_ops.py

from __future__ import annotations

import base64
import io
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd

# Make thumbnails small (chat-friendly)
THUMB_SIZE = (4, 3)     # inches
DPI = 90                # small but readable

def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight")
    buf.seek(0)
    enc = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return enc


# ============================================================
# Atomic decorator
# ============================================================
def atomic(fn):
    fn.__atomic__ = True
    return fn


# ============================================================
# HISTOGRAM
# ============================================================
@atomic
def hist(table: pd.DataFrame, column: str,
         bins: int = 30, title: str = None) -> Dict[str, Any]:

    if column not in table.columns:
        raise ValueError(f"column '{column}' not found")

    fig, ax = plt.subplots(figsize=THUMB_SIZE)
    table[column].dropna().hist(bins=bins, ax=ax)
    ax.set_xlabel(column)
    if title: ax.set_title(title)

    return {"image_base64": _fig_to_base64(fig)}


# ============================================================
# SCATTER
# ============================================================
@atomic
def scatter(table: pd.DataFrame,
            x: str, y: str,
            title: str = None) -> Dict[str, Any]:

    if x not in table.columns:
        raise ValueError(f"x column '{x}' not found")
    if y not in table.columns:
        raise ValueError(f"y column '{y}' not found")

    fig, ax = plt.subplots(figsize=THUMB_SIZE)
    ax.scatter(table[x], table[y], s=14, alpha=0.7)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if title: ax.set_title(title)

    return {"image_base64": _fig_to_base64(fig)}


# ============================================================
# COUNT PLOT  (bar chart of categorical)
# ============================================================
@atomic
def countplot(table: pd.DataFrame, column: str,
              title: str = None) -> Dict[str, Any]:

    if column not in table.columns:
        raise ValueError(f"column '{column}' not found")

    vc = table[column].value_counts(dropna=False)

    fig, ax = plt.subplots(figsize=THUMB_SIZE)
    vc.plot(kind="bar", ax=ax)
    ax.set_xlabel(column)
    ax.set_ylabel("count")
    if title: ax.set_title(title)

    return {"image_base64": _fig_to_base64(fig)}


# ============================================================
# LINE PLOT
# ============================================================
@atomic
def lineplot(table: pd.DataFrame, x: str, y: str,
             title: str = None) -> Dict[str, Any]:

    if x not in table.columns:
        raise ValueError(f"x column '{x}' not found")
    if y not in table.columns:
        raise ValueError(f"y column '{y}' not found")

    fig, ax = plt.subplots(figsize=THUMB_SIZE)
    ax.plot(table[x], table[y])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if title: ax.set_title(title)

    return {"image_base64": _fig_to_base64(fig)}


# ============================================================
# HEATMAP
# ============================================================
@atomic
def heatmap(table: pd.DataFrame,
            cols: list[str] = None,
            title: str = None) -> Dict[str, Any]:

    if cols is None:
        df = table.select_dtypes(include="number")
    else:
        for c in cols:
            if c not in table.columns:
                raise ValueError(f"column '{c}' not found")
        df = table[cols]

    corr = df.corr()

    fig, ax = plt.subplots(figsize=THUMB_SIZE)
    cax = ax.imshow(corr, cmap="viridis")
    fig.colorbar(cax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    if title: ax.set_title(title)

    return {"image_base64": _fig_to_base64(fig)}


# ============================================================
# Export registry
# ============================================================
ATOMIC_OPS = {
    "hist": hist,
    "scatter": scatter,
    "countplot": countplot,
    "lineplot": lineplot,
    "heatmap": heatmap,
}
