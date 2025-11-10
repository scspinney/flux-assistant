from __future__ import annotations
import base64
import io
import matplotlib.pyplot as plt
import pandas as pd

def atomic(fn):
    fn.__atomic__ = True
    return fn

def _encode_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close(fig)
    return encoded

@atomic
def plot_hist(*, table: pd.DataFrame, column: str, bins: int = 30, title: str | None = None):
    fig, ax = plt.subplots()
    data = table[column].dropna()
    ax.hist(data, bins=bins, edgecolor="black")
    ax.set_title(title or f"Histogram of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    return {"image_base64": _encode_png(fig)}

@atomic
def plot_count(*, table: pd.DataFrame, column: str, title: str | None = None):
    fig, ax = plt.subplots()
    vc = table[column].value_counts(dropna=False)
    vc.plot(kind="bar", ax=ax)
    ax.set_title(title or f"Count plot of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    return {"image_base64": _encode_png(fig)}

@atomic
def plot_scatter(*, table: pd.DataFrame, x: str, y: str, title: str | None = None):
    fig, ax = plt.subplots()
    ax.scatter(table[x], table[y], alpha=0.6)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{x} vs {y}")
    return {"image_base64": _encode_png(fig)}

@atomic
def plot_line(*, table: pd.DataFrame, x: str, y: str, title: str | None = None):
    fig, ax = plt.subplots()
    ax.plot(table[x], table[y])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or f"{x} vs {y}")
    return {"image_base64": _encode_png(fig)}

@atomic
def plot_heatmap(*, table: pd.DataFrame, columns: list[str], title: str | None = None):
    try:
        import seaborn as sns
    except Exception:
        raise RuntimeError("seaborn is required for plot_heatmap but is not installed.")
    fig, ax = plt.subplots()
    corr = table[columns].corr()
    sns.heatmap(corr, annot=False, cmap="viridis", ax=ax)
    ax.set_title(title or "Heatmap")
    return {"image_base64": _encode_png(fig)}
